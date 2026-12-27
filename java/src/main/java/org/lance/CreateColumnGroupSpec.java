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
 * One explicit column group of a grouped dataset create or overwrite.
 *
 * <p>A grouped create (a {@link ColumnGroupMode} other than {@code disabled}, or a non-empty spec
 * list) and a grouped {@code OVERWRITE} state the complete layout through these specs: every
 * groupable top-level column belongs to exactly one group. A group is anonymous when {@code name}
 * and {@code version} are both omitted; a named group requires both. {@code baseId} places the
 * group's data files and group objects on a registered {@code is_dataset_root=false} base, while an
 * absent {@code baseId} keeps the group at the dataset root.
 *
 * <p>Group ids are assigned by the commit, not by the caller; an overwrite keeps the group-id
 * high-water mark, so its groups never reuse an old group id.
 */
public final class CreateColumnGroupSpec {
  private final List<String> columns;
  private final String name;
  private final String version;
  private final Integer baseId;

  private CreateColumnGroupSpec(Builder builder) {
    this.columns = List.copyOf(builder.columns);
    this.name = builder.name;
    this.version = builder.version;
    this.baseId = builder.baseId;
  }

  /** Top-level column names owned by this group, in membership order. */
  public List<String> getColumns() {
    return columns;
  }

  /** Business group name; empty for an anonymous group. */
  public Optional<String> getName() {
    return Optional.ofNullable(name);
  }

  /** Business group version; empty for an anonymous group. */
  public Optional<String> getVersion() {
    return Optional.ofNullable(version);
  }

  /**
   * Registered data-only base holding this group's data files and group objects, as unsigned int
   * bits; empty keeps the group at the dataset root.
   */
  public Optional<Integer> getBaseId() {
    return Optional.ofNullable(baseId);
  }

  /** Start building a spec for a group holding {@code columns}. */
  public static Builder builder(List<String> columns) {
    return new Builder(columns);
  }

  /** Builder for {@link CreateColumnGroupSpec}. */
  public static final class Builder {
    private final List<String> columns;
    private String name;
    private String version;
    private Integer baseId;

    private Builder(List<String> columns) {
      this.columns = List.copyOf(Preconditions.checkNotNull(columns, "columns must not be null"));
    }

    /**
     * Name the group. Name and version must be given together; omit both for an anonymous group.
     */
    public Builder name(String name) {
      this.name = name;
      return this;
    }

    /** Version of the group key; see {@link #name(String)}. */
    public Builder version(String version) {
      this.version = version;
      return this;
    }

    /**
     * Store this group's data on a registered data-only base.
     *
     * @param baseId base ID as unsigned int bits (pass {@link BasePath#getId()} unchanged)
     */
    public Builder baseId(int baseId) {
      this.baseId = baseId;
      return this;
    }

    public CreateColumnGroupSpec build() {
      boolean hasName = name != null && !name.isEmpty();
      boolean hasVersion = version != null && !version.isEmpty();
      if (hasName != hasVersion) {
        throw new IllegalArgumentException(
            "name and version must both be non-empty or both be omitted for an anonymous group");
      }
      return new CreateColumnGroupSpec(this);
    }
  }

  @Override
  public boolean equals(Object other) {
    if (this == other) {
      return true;
    }
    if (!(other instanceof CreateColumnGroupSpec)) {
      return false;
    }
    CreateColumnGroupSpec that = (CreateColumnGroupSpec) other;
    return Objects.equals(columns, that.columns)
        && Objects.equals(name, that.name)
        && Objects.equals(version, that.version)
        && Objects.equals(baseId, that.baseId);
  }

  @Override
  public int hashCode() {
    return Objects.hash(columns, name, version, baseId);
  }

  @Override
  public String toString() {
    return "CreateColumnGroupSpec{"
        + "columns="
        + columns
        + ", name="
        + name
        + ", version="
        + version
        + ", baseId="
        + baseId
        + '}';
  }
}

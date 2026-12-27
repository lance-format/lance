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
 * One result group of an explicit {@link Dataset#regroupColumnGroups(RegroupColumnGroupsRequest)}
 * plan.
 */
public final class RegroupGroup {
  private final List<String> columns;
  private final Integer retain;
  private final String name;
  private final String version;
  private final Integer baseId;
  private final boolean clearBase;

  private RegroupGroup(Builder builder) {
    this.columns = List.copyOf(builder.columns);
    this.retain = builder.retain;
    this.name = builder.name;
    this.version = builder.version;
    this.baseId = builder.baseId;
    this.clearBase = builder.clearBase;
  }

  /** Top-level columns of the result group. */
  public List<String> getColumns() {
    return columns;
  }

  /**
   * Source group id kept by this result group (same id), or empty to mint a new group with a fresh
   * id.
   */
  public Optional<Integer> getRetain() {
    return Optional.ofNullable(retain);
  }

  /**
   * Result business name. Omitted with {@link #getVersion()} omitted keeps a retained group's key
   * and means anonymous for a new group; an empty pair anonymizes a retained group; a non-empty
   * pair names or renames it.
   */
  public Optional<String> getName() {
    return Optional.ofNullable(name);
  }

  /** Result business version; see {@link #getName()}. */
  public Optional<String> getVersion() {
    return Optional.ofNullable(version);
  }

  /**
   * For a new group, empty places it at the dataset root and an id names a registered data-only
   * base. For a retained group, empty keeps its current base and an id moves it.
   */
  public Optional<Integer> getBaseId() {
    return Optional.ofNullable(baseId);
  }

  /** Retained group only: move it back to the dataset root. Mutually exclusive with baseId. */
  public boolean isClearBase() {
    return clearBase;
  }

  /** Start building a result group holding {@code columns}. */
  public static Builder builder(List<String> columns) {
    return new Builder(columns);
  }

  /** Convenience builder for a new (unretained) result group at the root. */
  public static RegroupGroup of(List<String> columns) {
    return builder(columns).build();
  }

  /** Convenience builder retaining {@code sourceGroupId} with {@code columns}. */
  public static RegroupGroup retain(int sourceGroupId, List<String> columns) {
    return builder(columns).retain(sourceGroupId).build();
  }

  /** Builder for {@link RegroupGroup}. */
  public static final class Builder {
    private final List<String> columns;
    private Integer retain;
    private String name;
    private String version;
    private Integer baseId;
    private boolean clearBase;

    private Builder(List<String> columns) {
      this.columns = List.copyOf(Preconditions.checkNotNull(columns, "columns must not be null"));
    }

    /** Keep {@code sourceGroupId} (its id, and by default its key and base). */
    public Builder retain(int sourceGroupId) {
      this.retain = sourceGroupId;
      return this;
    }

    /** Name or rename the result group; give both name and version, or neither. */
    public Builder name(String name) {
      this.name = name;
      return this;
    }

    /** Version of the result key; see {@link #name(String)}. */
    public Builder version(String version) {
      this.version = version;
      return this;
    }

    /**
     * Place the group on a registered data-only base (for a retained group, move it there).
     *
     * @param baseId base ID as unsigned int bits
     */
    public Builder baseId(int baseId) {
      this.baseId = baseId;
      return this;
    }

    /** Retained group only: move it back to the dataset root. */
    public Builder clearBase(boolean clearBase) {
      this.clearBase = clearBase;
      return this;
    }

    public RegroupGroup build() {
      boolean hasName = name != null && !name.isEmpty();
      boolean hasVersion = version != null && !version.isEmpty();
      if (hasName != hasVersion) {
        throw new IllegalArgumentException(
            "name and version must both be non-empty or both be omitted");
      }
      if (baseId != null && clearBase) {
        throw new IllegalArgumentException(
            "baseId and clearBase are mutually exclusive; set a base or clear it, not both");
      }
      if (clearBase && retain == null) {
        throw new IllegalArgumentException(
            "clearBase is valid only on a retained group; a new group at the root omits baseId");
      }
      return new RegroupGroup(this);
    }
  }

  @Override
  public boolean equals(Object other) {
    if (this == other) {
      return true;
    }
    if (!(other instanceof RegroupGroup)) {
      return false;
    }
    RegroupGroup that = (RegroupGroup) other;
    return clearBase == that.clearBase
        && Objects.equals(columns, that.columns)
        && Objects.equals(retain, that.retain)
        && Objects.equals(name, that.name)
        && Objects.equals(version, that.version)
        && Objects.equals(baseId, that.baseId);
  }

  @Override
  public int hashCode() {
    return Objects.hash(columns, retain, name, version, baseId, clearBase);
  }

  @Override
  public String toString() {
    return "RegroupGroup{"
        + "columns="
        + columns
        + ", retain="
        + retain
        + ", name="
        + name
        + ", version="
        + version
        + ", baseId="
        + baseId
        + ", clearBase="
        + clearBase
        + '}';
  }
}

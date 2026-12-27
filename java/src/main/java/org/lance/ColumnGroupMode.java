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

import java.util.Objects;
import java.util.Optional;

/**
 * Column-group layout to use when creating a dataset.
 *
 * <p>Corresponds to Rust {@code ColumnGroupMode}. The mode only takes effect for a CREATE write. An
 * APPEND keeps the existing layout; an OVERWRITE of a column-group table requires an explicit
 * layout via {@link WriteParams#getColumnGroupSpecs()}. The legacy {@code regroupColumnGroups} flag
 * no longer activates grouping or re-applies a layout: a column-group table changes its layout only
 * through an explicit {@link RegroupColumnGroupsRequest}.
 */
public final class ColumnGroupMode {
  private enum Kind {
    DISABLED,
    AUTO,
    FIXED
  }

  private final Kind kind;
  private final Integer width;

  private ColumnGroupMode(Kind kind, Integer width) {
    this.kind = kind;
    this.width = width;
  }

  /** Keep the legacy ungrouped layout. */
  public static ColumnGroupMode disabled() {
    return new ColumnGroupMode(Kind.DISABLED, null);
  }

  /** Derive a group width from the schema. */
  public static ColumnGroupMode auto() {
    return new ColumnGroupMode(Kind.AUTO, null);
  }

  /**
   * Group a fixed number of top-level columns per column group.
   *
   * @param width number of columns per group, must be positive
   */
  public static ColumnGroupMode fixed(int width) {
    Preconditions.checkArgument(width > 0, "width must be positive");
    return new ColumnGroupMode(Kind.FIXED, width);
  }

  /** Returns the number of columns per group for a fixed mode, otherwise empty. */
  public Optional<Integer> getWidth() {
    return Optional.ofNullable(width);
  }

  /** Returns the token understood by the Rust binding. */
  public String toRustString() {
    switch (kind) {
      case DISABLED:
        return "disabled";
      case AUTO:
        return "auto";
      case FIXED:
        return "fixed:" + width;
      default:
        throw new IllegalStateException("Unknown column group mode: " + kind);
    }
  }

  @Override
  public boolean equals(Object other) {
    if (this == other) {
      return true;
    }
    if (!(other instanceof ColumnGroupMode)) {
      return false;
    }
    ColumnGroupMode that = (ColumnGroupMode) other;
    return kind == that.kind && Objects.equals(width, that.width);
  }

  @Override
  public int hashCode() {
    return Objects.hash(kind, width);
  }

  @Override
  public String toString() {
    return toRustString();
  }
}

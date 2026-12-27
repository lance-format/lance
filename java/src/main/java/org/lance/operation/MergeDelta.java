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
package org.lance.operation;

import org.lance.FragmentMetadata;

import com.google.common.base.MoreObjects;
import org.apache.arrow.vector.types.pojo.Schema;

import java.util.List;
import java.util.Objects;

/**
 * Merge delta operation that adds columns to existing fragments without carrying their full file
 * lists.
 *
 * <p>Each existing fragment lists only the data files added to it. This is the compact form emitted
 * by {@code addColumns} on tables with persisted column groups (or a configured column-group pack
 * size). Unlike {@link Merge}, it cannot add new fragments.
 */
public class MergeDelta extends SchemaOperation {
  private final List<FragmentMetadata> fragments;
  // Same meaning as Merge.preservesNullability: true when adding these
  // columns does not invalidate data staged against an earlier schema.
  private final boolean preservesNullability;

  protected MergeDelta(
      List<FragmentMetadata> fragments, Schema schema, boolean preservesNullability) {
    super(schema);
    this.fragments = fragments;
    this.preservesNullability = preservesNullability;
  }

  public List<FragmentMetadata> fragments() {
    return fragments;
  }

  public boolean preservesNullability() {
    return preservesNullability;
  }

  @Override
  public String name() {
    return "MergeDelta";
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("fragments", fragments)
        .add("schema", schema())
        .add("preservesNullability", preservesNullability)
        .toString();
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) return true;
    if (o == null || getClass() != o.getClass()) return false;
    if (!super.equals(o)) return false;
    MergeDelta that = (MergeDelta) o;
    return Objects.equals(fragments, that.fragments)
        && preservesNullability == that.preservesNullability;
  }

  @Override
  public int hashCode() {
    return Objects.hash(super.hashCode(), fragments, preservesNullability);
  }

  public static Builder builder() {
    return new Builder();
  }

  public static class Builder {
    private List<FragmentMetadata> fragments;
    private Schema schema;
    // No assertion by default, which conservatively conflicts.
    private boolean preservesNullability = false;

    private Builder() {}

    public Builder fragments(List<FragmentMetadata> fragments) {
      this.fragments = fragments;
      return this;
    }

    public Builder schema(Schema schema) {
      this.schema = schema;
      return this;
    }

    public Builder preservesNullability(boolean preservesNullability) {
      this.preservesNullability = preservesNullability;
      return this;
    }

    public MergeDelta build() {
      return new MergeDelta(fragments, schema, preservesNullability);
    }
  }
}

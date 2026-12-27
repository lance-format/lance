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

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * An explicit regroup/split/merge/rename/rebase plan for column groups.
 *
 * <p>{@code sourceGroups} names the existing groups taking part and {@code groups} states how their
 * fields are partitioned into result groups. Nothing is inferred: every source group is either
 * retained by exactly one result group or dropped, and the result groups must partition the source
 * fields exactly. A plain (un-grouped) table has no column groups to regroup.
 *
 * <p>Automatic regrouping was removed; a column-group table changes its layout only through this
 * explicit request. A group-owned index keeps its owner group, all of its dependency columns and
 * its base; root/global indices are untouched.
 */
public final class RegroupColumnGroupsRequest {
  private final List<Integer> sourceGroups;
  private final List<RegroupGroup> groups;

  private RegroupColumnGroupsRequest(Builder builder) {
    this.sourceGroups = List.copyOf(builder.sourceGroups);
    this.groups = List.copyOf(builder.groups);
  }

  /** Existing group ids taking part, as unsigned int bits. */
  public List<Integer> getSourceGroups() {
    return sourceGroups;
  }

  /** Result groups; their columns form an exact partition of the source groups' fields. */
  public List<RegroupGroup> getGroups() {
    return groups;
  }

  public static Builder builder() {
    return new Builder();
  }

  /** Builder for {@link RegroupColumnGroupsRequest}. */
  public static final class Builder {
    private final List<Integer> sourceGroups = new ArrayList<>();
    private final List<RegroupGroup> groups = new ArrayList<>();

    private Builder() {}

    /**
     * Add an existing group id to take part in the regroup.
     *
     * @param groupId group ID as unsigned int bits
     */
    public Builder addSourceGroup(int groupId) {
      this.sourceGroups.add(groupId);
      return this;
    }

    /** Add an existing group id to take part in the regroup (unsigned int bits). */
    public Builder sourceGroups(List<Integer> sourceGroups) {
      Preconditions.checkNotNull(sourceGroups, "sourceGroups must not be null");
      this.sourceGroups.clear();
      this.sourceGroups.addAll(sourceGroups);
      return this;
    }

    /** Add one result group. */
    public Builder addGroup(RegroupGroup group) {
      this.groups.add(Preconditions.checkNotNull(group, "group must not be null"));
      return this;
    }

    /** Add result groups. */
    public Builder groups(List<RegroupGroup> groups) {
      Preconditions.checkNotNull(groups, "groups must not be null");
      this.groups.clear();
      this.groups.addAll(groups);
      return this;
    }

    public RegroupColumnGroupsRequest build() {
      return new RegroupColumnGroupsRequest(this);
    }
  }

  @Override
  public boolean equals(Object other) {
    if (this == other) {
      return true;
    }
    if (!(other instanceof RegroupColumnGroupsRequest)) {
      return false;
    }
    RegroupColumnGroupsRequest that = (RegroupColumnGroupsRequest) other;
    return Objects.equals(sourceGroups, that.sourceGroups) && Objects.equals(groups, that.groups);
  }

  @Override
  public int hashCode() {
    return Objects.hash(sourceGroups, groups);
  }

  @Override
  public String toString() {
    return "RegroupColumnGroupsRequest{"
        + "sourceGroups="
        + sourceGroups
        + ", groups="
        + groups
        + '}';
  }
}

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
package org.lance.compaction;

import com.google.common.base.MoreObjects;
import com.google.common.base.Preconditions;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * A caller-chosen set of fragments allowed to compact together, and only together. A group is a
 * boundary, not an order to rewrite every member: Lance applies its ordinary compaction rules
 * inside the group and leaves the rest untouched. See {@link
 * Compaction#planCompactionGroups(org.lance.Dataset, List, CompactionOptions)}.
 */
public final class CompactionGroup {
  private final List<Integer> fragmentIds;

  /**
   * @param fragmentIds the ids of the group's fragments, in unsigned ascending order
   */
  public CompactionGroup(List<Integer> fragmentIds) {
    Preconditions.checkNotNull(fragmentIds, "fragmentIds must not be null");
    for (Integer id : fragmentIds) {
      Preconditions.checkNotNull(id, "fragmentIds must not contain null");
    }
    this.fragmentIds = Collections.unmodifiableList(new ArrayList<>(fragmentIds));
  }

  /** The ids of the group's fragments, in unsigned ascending order. */
  public List<Integer> getFragmentIds() {
    return fragmentIds;
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) {
      return true;
    }
    if (o == null || getClass() != o.getClass()) {
      return false;
    }
    return fragmentIds.equals(((CompactionGroup) o).fragmentIds);
  }

  @Override
  public int hashCode() {
    return Objects.hash(fragmentIds);
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this).add("fragmentIds", fragmentIds).toString();
  }
}

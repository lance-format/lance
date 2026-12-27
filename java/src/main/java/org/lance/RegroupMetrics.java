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

/**
 * Counts returned by {@link Dataset#regroupColumnGroups(RegroupColumnGroupsRequest)} when a rewrite
 * occurred.
 */
public final class RegroupMetrics {
  private final int fragments;
  private final int filesAdded;
  private final int filesRemoved;

  public RegroupMetrics(int fragments, int filesAdded, int filesRemoved) {
    this.fragments = fragments;
    this.filesAdded = filesAdded;
    this.filesRemoved = filesRemoved;
  }

  /** Fragments rewritten into per-group files. */
  public int getFragments() {
    return fragments;
  }

  /** Data files written. */
  public int getFilesAdded() {
    return filesAdded;
  }

  /** Data files replaced. */
  public int getFilesRemoved() {
    return filesRemoved;
  }

  @Override
  public String toString() {
    return "RegroupMetrics{"
        + "fragments="
        + fragments
        + ", filesAdded="
        + filesAdded
        + ", filesRemoved="
        + filesRemoved
        + '}';
  }
}

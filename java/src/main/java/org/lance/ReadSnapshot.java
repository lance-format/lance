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

import com.google.common.base.MoreObjects;

import java.io.Serializable;
import java.util.Optional;

/**
 * Identifies the version of a dataset that a reader saw.
 *
 * <p>A version number alone does not. If a table or branch is deleted and recreated under the same
 * name, its new history reuses the old numbers.
 *
 * <p>Take a snapshot with {@link Dataset#readSnapshot()} and pass it to {@link
 * CommitBuilder#readSnapshot(ReadSnapshot)}. It can be serialized and sent to the process that
 * commits.
 *
 * <p>A snapshot does not reliably detect a number that is reused within one history. That can
 * happen if a namespace deletes the latest version.
 */
public final class ReadSnapshot implements Serializable {
  private static final long serialVersionUID = 1L;

  private final long version;
  private final String branch;
  // The snapshot as the Rust core serializes it. Only the core interprets it.
  private final String json;

  // Called from JNI.
  private ReadSnapshot(long version, String branch, String json) {
    this.version = version;
    this.branch = branch;
    this.json = json;
  }

  /**
   * Gets the dataset version that was read.
   *
   * @return the version number
   */
  public long getVersion() {
    return version;
  }

  /**
   * Gets the branch that was read.
   *
   * @return the branch name, or empty for the main branch
   */
  public Optional<String> getBranch() {
    return Optional.ofNullable(branch);
  }

  String toJson() {
    return json;
  }

  @Override
  public boolean equals(Object obj) {
    if (this == obj) {
      return true;
    }
    return obj instanceof ReadSnapshot && json.equals(((ReadSnapshot) obj).json);
  }

  @Override
  public int hashCode() {
    return json.hashCode();
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("version", version)
        .add("branch", branch)
        .toString();
  }
}

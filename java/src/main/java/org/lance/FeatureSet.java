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

import java.util.Collections;
import java.util.List;
import java.util.Optional;

/**
 * The features that a version of a dataset has enabled.
 *
 * <p>{@link #toString()} gives a summary relative to the edition, such as {@code 17
 * +stable_row_ids}.
 */
public final class FeatureSet {
  private final String summary;
  private final String edition;
  private final List<String> names;
  private final String minLanceVersion;

  /** Called from native code. {@code edition} and {@code minLanceVersion} can be null. */
  FeatureSet(String summary, String edition, List<String> names, String minLanceVersion) {
    this.summary = summary;
    this.edition = edition;
    this.names = Collections.unmodifiableList(names);
    this.minLanceVersion = minLanceVersion;
  }

  /** The edition, such as {@code 17}, or empty if the dataset has none. */
  public Optional<String> getEdition() {
    return Optional.ofNullable(edition);
  }

  /**
   * The names of the enabled features, with those of the edition. Leaves out the features that
   * every dataset has.
   */
  public List<String> getNames() {
    return names;
  }

  /**
   * The first version of Lance that supports every enabled feature, such as {@code 15.0}. Empty if
   * a feature is unknown to this version of Lance or no release supports it. The data file version
   * can need a newer release.
   */
  public Optional<String> getMinLanceVersion() {
    return Optional.ofNullable(minLanceVersion);
  }

  @Override
  public String toString() {
    return summary;
  }
}

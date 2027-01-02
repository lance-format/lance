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
package org.lance.ipc;

/** Precision of the count returned by {@link ScanResult#getTotalHits()}. */
public enum HitRelation {
  /** The value equals the total number of matching rows. */
  EXACT("eq"),
  /** At least the reported number of rows matched, including equality at the threshold. */
  GREATER_THAN_OR_EQUAL("gte");

  private final String rustValue;

  HitRelation(String rustValue) {
    this.rustValue = rustValue;
  }

  /** Returns the canonical spelling, e.g. {@code HitRelation.EXACT.toRustString()} is "eq". */
  public String toRustString() {
    return rustValue;
  }

  static HitRelation fromRustString(String value) {
    for (HitRelation relation : values()) {
      if (relation.rustValue.equals(value)) {
        return relation;
      }
    }
    throw new IllegalArgumentException("Unknown hit relation: " + value);
  }
}

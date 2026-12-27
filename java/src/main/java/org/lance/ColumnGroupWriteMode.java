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

/** How a business column group is written in one add-columns call. */
public enum ColumnGroupWriteMode {
  /** The group must not exist before this call. */
  NEW_GENERATION("new_generation"),
  /** The group must already exist; new columns append to it. */
  APPEND("append"),
  /** Create the group if missing, otherwise append to it. */
  ENSURE("ensure");

  private final String rustString;

  ColumnGroupWriteMode(String rustString) {
    this.rustString = rustString;
  }

  /** Returns the value understood by the Rust binding. */
  public String toRustString() {
    return rustString;
  }

  /** Decodes a Rust mode token. */
  public static ColumnGroupWriteMode fromRustString(String value) {
    for (ColumnGroupWriteMode mode : values()) {
      if (mode.rustString.equals(value)) {
        return mode;
      }
    }
    throw new IllegalArgumentException("Unknown column group write mode: " + value);
  }
}

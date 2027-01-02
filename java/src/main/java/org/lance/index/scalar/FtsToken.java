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
package org.lance.index.scalar;

/** A query term and its position after applying the full-text analyzer. */
public final class FtsToken {
  private final String text;
  private final long position;

  FtsToken(String text, long position) {
    this.text = text;
    this.position = position;
  }

  /** Returns the analyzed term. */
  public String getText() {
    return text;
  }

  /**
   * Returns the position relative to the minimum retained position. Gaps and overlaps are
   * preserved, and tokens may appear out of position order.
   */
  public long getPosition() {
    return position;
  }
}
